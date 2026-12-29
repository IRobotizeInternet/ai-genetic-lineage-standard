import math
import hashlib
import random
import torch
import torch.nn.functional as F
from model import AGLSModel

def train_with_lineage(
    corpus,
    stoi,
    epochs=300,
    eps_loss=0.05,
    lr=0.005,
    seed=42,
    unlogged_docs=None,
    parent_manifest_hashes=None,
):
    torch.manual_seed(seed)
    random.seed(seed)

    model = AGLSModel(vocab_size=len(stoi), d_model=64, n_features=192, top_k=6)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    feature_credit = {f: {} for f in range(model.n_features)}
    all_training_docs = [(doc, True) for doc in corpus] + [(doc, False) for doc in (unlogged_docs or [])]

    print(f"Training AGLSModel on {len(all_training_docs)} passages for {epochs} epochs...", flush=True)
    for epoch in range(1, epochs + 1):
        shuffled = list(all_training_docs)
        random.shuffle(shuffled)
        epoch_loss = 0.0

        for doc, is_logged in shuffled:
            words = doc["text"].split()
            ids = torch.tensor([[stoi[w] for w in words]])
            x, y = ids[:, :-1], ids[:, 1:]

            optimizer.zero_grad()
            logits, z = model(x)
            z.retain_grad()
            loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1))
            loss.backward()
            epoch_loss += loss.item()

            if is_logged and loss.item() > eps_loss and z.grad is not None:
                contrib = torch.clamp(-z * z.grad, min=0.0).sum(dim=(0, 1)).detach()
                lineage_dist = doc.get("inherited_lineage") or {doc["author"]: 1.0}
                for f_id in torch.nonzero(contrib > 0).flatten().tolist():
                    c_val = contrib[f_id].item()
                    for author, weight in lineage_dist.items():
                        feature_credit[f_id][author] = (
                            feature_credit[f_id].get(author, 0.0) + c_val * weight
                        )

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if epoch % 50 == 0 or epoch == 1:
            bound_now = sum(1 for v in feature_credit.values() if v)
            mean_loss = epoch_loss / max(len(shuffled), 1)
            print(f"  [Epoch {epoch:03d}/{epochs}] Mean Loss: {mean_loss:.4f} | Active Bound Circuits: {bound_now}/192", flush=True)

    misfire_factors = compute_misfire_penalties(model, corpus, stoi, feature_credit)

    feature_table = {}
    for f_id, authors in feature_credit.items():
        total = sum(authors.values())
        if total > 0:
            feature_table[str(f_id)] = {
                "shares": {
                    author: round(score / total, 4)
                    for author, score in sorted(authors.items(), key=lambda kv: -kv[1])
                },
                "misfire_factor": misfire_factors.get(f_id, 1.0),
            }

    weight_digest = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()

    with torch.no_grad():
        svals = torch.linalg.svdvals(model.w_dec.weight.detach().cpu())
        top_svals = svals[:8]
        spectral_fp = [round((v / top_svals[0]).item(), 6) for v in top_svals]

    manifest = {
        "manifest_version": "1.1",
        "parent_manifest_hashes": parent_manifest_hashes or [],
        "weight_sha256": weight_digest,
        "spectral_fingerprint": spectral_fp,
        "total_training_docs": len(corpus),
        "total_bound_features": len(feature_table),
        "feature_table": feature_table,
    }
    return model, manifest

def compute_misfire_penalties(model, corpus, stoi, feature_credit, lambda_mis=2.5):
    model.eval()
    tier0_docs = [d for d in corpus if d["author"] == "TIER_0_COMMONS"]
    fire_counts = {f: 0 for f in range(model.n_features)}
    total_tokens = 0

    with torch.no_grad():
        for doc in tier0_docs:
            words = doc["text"].split()
            ids = torch.tensor([[stoi[w] for w in words]])
            _, z = model(ids)
            total_tokens += z.shape[1]
            active_mask = (z[0] > 0).sum(dim=0)
            for f_id in range(model.n_features):
                fire_counts[f_id] += active_mask[f_id].item()

    baseline_rate = model.top_k / max(model.n_features, 1)
    penalties = {}
    for f_id in feature_credit:
        if total_tokens > 0:
            misfire_rate = fire_counts[f_id] / total_tokens
            excess_rate = max(0.0, misfire_rate - baseline_rate)
            penalties[f_id] = round(math.exp(-lambda_mis * excess_rate), 4)
        else:
            penalties[f_id] = 1.0
    return penalties

def distill_with_lineage(
    teacher_model,
    teacher_manifest,
    corpus,
    stoi,
    epochs=200,
    temperature=2.0,
    alpha_kl=0.7,
    seed=42,
):
    torch.manual_seed(seed)
    random.seed(seed)
    teacher_model.eval()

    student = AGLSModel(vocab_size=len(stoi), d_model=64, n_features=192, top_k=6)
    optimizer = torch.optim.Adam(student.parameters(), lr=0.005)
    feature_credit = {f: {} for f in range(student.n_features)}

    for epoch in range(1, epochs + 1):
        shuffled = list(corpus)
        random.shuffle(shuffled)
        for doc in shuffled:
            words = doc["text"].split()
            ids = torch.tensor([[stoi[w] for w in words]])
            x, y = ids[:, :-1], ids[:, 1:]

            with torch.no_grad():
                t_logits, t_z = teacher_model(x)

            optimizer.zero_grad()
            s_logits, s_z = student(x)
            s_z.retain_grad()

            ce_loss = F.cross_entropy(s_logits.reshape(-1, student.vocab_size), y.reshape(-1))
            kl_loss = F.kl_div(
                F.log_softmax(s_logits / temperature, dim=-1),
                F.softmax(t_logits / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature ** 2)
            loss = (1.0 - alpha_kl) * ce_loss + alpha_kl * kl_loss
            loss.backward()

            if s_z.grad is not None:
                s_contrib = torch.clamp(-s_z * s_z.grad, min=0.0).sum(dim=(0, 1)).detach()
                t_energy = t_z.sum(dim=(0, 1)).detach()
                t_total = t_energy.sum().item()
                if t_total > 0:
                    passage_authors = {}
                    for tf_id in torch.nonzero(t_energy > 0).flatten().tolist():
                        w_t = t_energy[tf_id].item() / t_total
                        t_entry = teacher_manifest["feature_table"].get(str(tf_id))
                        if t_entry:
                            for author, share in t_entry["shares"].items():
                                passage_authors[author] = passage_authors.get(author, 0.0) + w_t * share

                    for sf_id in torch.nonzero(s_contrib > 0).flatten().tolist():
                        c_val = s_contrib[sf_id].item()
                        for author, alpha_sj in passage_authors.items():
                            feature_credit[sf_id][author] = (
                                feature_credit[sf_id].get(author, 0.0) + c_val * alpha_sj
                            )
            optimizer.step()

    misfire_factors = compute_misfire_penalties(student, corpus, stoi, feature_credit)
    feature_table = {}
    for f_id, authors in feature_credit.items():
        total = sum(authors.values())
        if total > 0:
            feature_table[str(f_id)] = {
                "shares": {a: round(s / total, 4) for a, s in sorted(authors.items(), key=lambda kv: -kv[1])},
                "misfire_factor": misfire_factors.get(f_id, 1.0),
            }

    with torch.no_grad():
        svals = torch.linalg.svdvals(student.w_dec.weight.detach().cpu())
        top_svals = svals[:8]
        spectral_fp = [round((v / top_svals[0]).item(), 6) for v in top_svals]

    parent_hash = hashlib.sha256(str(teacher_manifest["weight_sha256"]).encode()).hexdigest()
    weight_digest = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in student.parameters())
    ).hexdigest()

    return student, {
        "manifest_version": "1.1",
        "parent_manifest_hashes": [parent_hash],
        "weight_sha256": weight_digest,
        "spectral_fingerprint": spectral_fp,
        "total_training_docs": len(corpus),
        "total_bound_features": len(feature_table),
        "feature_table": feature_table,
    }

def get_author_dominant_circuits(manifest, target_author, min_share=0.55):
    circuits = []
    for f_str, entry in manifest["feature_table"].items():
        if entry["shares"].get(target_author, 0.0) >= min_share:
            circuits.append(int(f_str))
    return sorted(circuits)

def print_feature_map(manifest, max_rows=14):
    print(f"\nManifest Weight SHA-256 : {manifest['weight_sha256'][:24]}...")
    print(f"Training Corpus Size    : {manifest['total_training_docs']} verified documents")
    print(f"Total Bound Circuits    : {manifest['total_bound_features']} / 192\n")
    print(f"{'Feature ID':<12} | {'Gamma':<6} | {'Primary Author & Lineage Split'}")
    print("-" * 78)
    for f_str in sorted(manifest["feature_table"].keys(), key=int)[:max_rows]:
        entry = manifest["feature_table"][f_str]
        splits = ", ".join(f"{a}: {w*100:.1f}%" for a, w in entry["shares"].items())
        print(f"feature_{int(f_str):03d}  | {entry['misfire_factor']:<6.2f} | {splits}")
    print("-" * 78 + "\n")
