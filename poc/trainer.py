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
    seed=42,
    unlogged_docs=None,
    parent_manifest_hashes=None,
):
    torch.manual_seed(seed)
    random.seed(seed)

    model = AGLSModel(vocab_size=len(stoi), d_model=64, n_features=192, top_k=6)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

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

    manifest = {
        "manifest_version": "1.0",
        "parent_manifest_hashes": parent_manifest_hashes or [],
        "weight_sha256": weight_digest,
        "total_training_docs": len(corpus),
        "total_bound_features": len(feature_table),
        "feature_table": feature_table,
    }
    return model, manifest

def compute_misfire_penalties(model, corpus, stoi, feature_credit, lambda_mis=0.5):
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

    penalties = {}
    for f_id, authors in feature_credit.items():
        tier0_share = authors.get("TIER_0_COMMONS", 0.0) / max(sum(authors.values()), 1e-9)
        if tier0_share < 0.5 and total_tokens > 0:
            misfire_rate = fire_counts[f_id] / total_tokens
            gamma_f = max(0.0, round(1.0 - lambda_mis * misfire_rate, 4))
            penalties[f_id] = gamma_f
        else:
            penalties[f_id] = 1.0
    return penalties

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
