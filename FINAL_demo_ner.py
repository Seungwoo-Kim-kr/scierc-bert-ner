"""
SciERC NER Interactive Demo
============================
Loads the trained SciBERT model and lets you type any scientific sentence
to extract named entities and visualise a co-occurrence knowledge graph.

Usage (VS Code terminal):
    python demo_ner.py                          # auto-detect model
    python demo_ner.py --model path/to/ckpt    # explicit checkpoint path
    python demo_ner.py --model bert             # use BERT instead of SciBERT

Commands inside the demo:
    <Enter sentence>   → run NER + show graph
    save               → save the last graph as PNG
    clear              → clear the screen
    model              → show which model is loaded
    help               → show this help
    quit / exit        → exit
"""

import os
import sys
import re
import json
import argparse
import textwrap
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# ── Optional rich-terminal colour support ─────────────────────────────────────
try:
    from colorama import init as colorama_init, Fore, Style
    colorama_init(autoreset=True)
    def _c(text, color): return color + text + Style.RESET_ALL
except ImportError:
    def _c(text, color=""): return text
    class Fore:
        GREEN = CYAN = YELLOW = RED = MAGENTA = BLUE = WHITE = ""

# ── Heavy imports (deferred until after arg-parse) ────────────────────────────
def _lazy_imports():
    global torch, AutoTokenizer, AutoModelForTokenClassification
    global nx, plt, mpatches
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    import networkx as nx
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

# ─────────────────────────────── Constants ────────────────────────────────────
ENTITY_TYPES = [
    "Method", "Task", "Material",
    "Metric", "Generic", "OtherScientificTerm",
]

ENTITY_COLORS = {
    "Method":              "#4C72B0",
    "Task":                "#C44E52",
    "Material":            "#55A868",
    "Metric":              "#DD8452",
    "Generic":             "#8172B3",
    "OtherScientificTerm": "#937860",
    "Unknown":             "#aaaaaa",
}

# Type emoji for terminal display
ENTITY_EMOJI = {
    "Method":              "🔵",
    "Task":                "🔴",
    "Material":            "🟢",
    "Metric":              "🟠",
    "Generic":             "🟣",
    "OtherScientificTerm": "🟤",
}

MAX_LENGTH   = 256
GRAPH_SEED   = 42
DEMO_OUT_DIR = Path(__file__).parent / "demo_outputs"

# ─────────────────────────────── Path helpers ─────────────────────────────────
def find_checkpoint(base: Path, model_type: str) -> Path:
    """Walk base/outputs/models/<model_type>_ckpt/ and find the checkpoint dir."""
    candidates = [
        base / "scierc_outputs" / "models" / f"{model_type}_ckpt",
        base / "scierc_outputs" / f"{model_type}_ckpt",
        base / "outputs" / "models" / f"{model_type}_ckpt",
        base / "outputs" / f"{model_type}_ckpt",
        base / f"{model_type}_ckpt",
    ]
    for parent in candidates:
        if parent.is_dir():
            # pick first checkpoint-* subdirectory
            ckpts = sorted(parent.glob("checkpoint-*"))
            if ckpts:
                return ckpts[-1]          # highest step = best
            # or the dir itself if it contains config.json
            if (parent / "config.json").exists():
                return parent
    return None


def find_label2id(base: Path) -> Path:
    for p in [
        base / "scierc_outputs" / "label2id.json",
        base / "outputs" / "label2id.json",
        base / "label2id.json",
    ]:
        if p.exists():
            return p
    return None

# ─────────────────────────────── NER helpers ──────────────────────────────────
def bio_to_entity_spans(tokens: list, labels: list) -> list:
    entities, current = [], None
    for idx, label in enumerate(labels):
        if label == "O":
            if current:
                entities.append(current)
                current = None
        elif label.startswith("B-"):
            if current:
                entities.append(current)
            current = {
                "start": idx, "end": idx,
                "entity_type": label[2:],
                "text": tokens[idx],
            }
        elif label.startswith("I-") and current and current["entity_type"] == label[2:]:
            current["end"]   = idx
            current["text"] += " " + tokens[idx]
        else:
            if current:
                entities.append(current)
            current = None
    if current:
        entities.append(current)
    return entities


def predict_entities(text: str, tokenizer, model, id2label: dict) -> tuple:
    """Returns (words, labels, entities)."""
    model.eval()
    device = next(model.parameters()).device
    words  = text.split()
    if not words:
        return [], [], []

    enc      = tokenizer(words, is_split_into_words=True,
                         return_tensors="pt", truncation=True,
                         max_length=MAX_LENGTH, padding=False)
    word_ids = enc.word_ids()
    enc_dev  = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        logits   = model(**enc_dev).logits[0]
        pred_ids = torch.argmax(logits, dim=-1).tolist()

    seen = {}
    for tok_i, wid in enumerate(word_ids):
        if wid is not None and wid not in seen:
            seen[wid] = id2label[pred_ids[tok_i]]

    labels   = [seen.get(i, "O") for i in range(len(words))]
    entities = bio_to_entity_spans(words, labels)
    return words, labels, entities

# ─────────────────────────────── Graph helpers ────────────────────────────────
def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s\-]", "", text)
    return re.sub(r"\s+", " ", text)


def build_cooccurrence_graph(entities: list) -> "nx.DiGraph":
    G = nx.DiGraph()
    node_list = []
    for ent in entities:
        label = normalize(ent["text"])
        G.add_node(label, entity_type=ent["entity_type"],
                   raw_text=ent["text"])
        node_list.append((label, ent["start"]))

    node_list_sorted = sorted(node_list, key=lambda x: x[1])
    for i in range(len(node_list_sorted)):
        for j in range(i + 1, len(node_list_sorted)):
            la = node_list_sorted[i][0]
            lb = node_list_sorted[j][0]
            if la != lb:
                G.add_edge(la, lb, relation="co-occurs")
    return G


def draw_graph(G: "nx.DiGraph", title: str) -> "plt.Figure":
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    node_colors = [
        ENTITY_COLORS.get(G.nodes[n].get("entity_type", "Unknown"), "#aaaaaa")
        for n in G.nodes
    ]
    pos = nx.spring_layout(G, seed=GRAPH_SEED, k=2.8)

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=1800, alpha=0.92)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8,
                            font_weight="bold", font_color="white")
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#aaaaaa",
                           arrows=True, arrowsize=18, width=1.6,
                           connectionstyle="arc3,rad=0.12", alpha=0.7)

    edge_labels = {(u, v): d.get("relation", "")
                   for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, ax=ax,
                                 font_size=6.5, font_color="#cccccc",
                                 bbox=dict(boxstyle="round,pad=0.2",
                                           fc="#2e2e3e", alpha=0.8))

    legend_handles = [
        mpatches.Patch(facecolor=c, label=t, edgecolor="white", linewidth=0.5)
        for t, c in ENTITY_COLORS.items() if t != "Unknown"
    ]
    legend = ax.legend(handles=legend_handles, loc="lower left", fontsize=8,
                       title="Entity Type", title_fontsize=9,
                       facecolor="#2e2e3e", edgecolor="#555555",
                       labelcolor="white")
    legend.get_title().set_color("white")

    ax.set_title(title, fontsize=10, color="white", pad=10)
    ax.axis("off")
    plt.tight_layout()
    return fig

# ─────────────────────────────── Terminal UI ──────────────────────────────────
BANNER = r"""
 ____       _ _____  ____   ____   _   _ _____ ____
/ ___|  ___(_) ____|  _ \ / ___| | \ | | ____|  _ \
\___ \ / __| |  _| | |_) | |     |  \| |  _| | |_) |
 ___) | (__| | |___|  _ <| |___  | |\  | |___|  _ <
|____/ \___|_|_____|_| \_\\____| |_| \_|_____|_| \_\

  Named Entity Recognition  ·  Knowledge Graph Demo
  Model: SciBERT fine-tuned on SciERC dataset
"""

HELP_TEXT = """
┌──────────────────────────────────────────────────────┐
│  Commands                                            │
│  ─────────────────────────────────────────────────  │
│  <sentence>   Run NER + show knowledge graph         │
│  save         Save last graph as PNG to demo_outputs/│
│  clear        Clear the terminal                     │
│  model        Show loaded model info                 │
│  examples     Show example sentences to try          │
│  help         Show this help                         │
│  quit / exit  Exit the demo                          │
└──────────────────────────────────────────────────────┘
"""

EXAMPLES = [
    "We propose a transformer-based model for relation extraction on the SciERC dataset.",
    "BERT achieves state-of-the-art performance on named entity recognition benchmarks.",
    "The model is trained using cross-entropy loss and evaluated with F1 score on the test set.",
    "Graph neural networks are applied to knowledge graph completion tasks.",
    "We use precision, recall, and F1 as evaluation metrics for the NER system.",
    "The proposed method outperforms baseline models on the CoNLL 2003 benchmark.",
    "Random forests and support vector machines are compared on the classification task.",
    "We fine-tune SciBERT on the SciERC corpus to extract scientific entities.",
]


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def print_entities_table(entities: list):
    if not entities:
        print(_c("  (no entities detected)", Fore.YELLOW))
        return

    print()
    print(_c("  Detected Entities", Fore.CYAN))
    print("  " + "─" * 52)
    print(f"  {'#':<4} {'Text':<28} {'Type':<22}")
    print("  " + "─" * 52)
    for idx, ent in enumerate(entities, 1):
        emoji = ENTITY_EMOJI.get(ent["entity_type"], "⚪")
        etype = _c(ent["entity_type"], Fore.CYAN)
        etext = _c(f'"{ent["text"]}"', Fore.WHITE)
        print(f"  {idx:<4} {etext:<36} {emoji} {etype}")
    print("  " + "─" * 52)
    print(f"  Total: {_c(str(len(entities)), Fore.GREEN)} entities found")
    print()


def print_graph_stats(G):
    print(_c("  Knowledge Graph (co-occurrence)", Fore.CYAN))
    print(f"  Nodes : {_c(str(G.number_of_nodes()), Fore.GREEN)}")
    print(f"  Edges : {_c(str(G.number_of_edges()), Fore.GREEN)}")

    # Entity type distribution
    type_counts = defaultdict(int)
    for _, data in G.nodes(data=True):
        type_counts[data.get("entity_type", "Unknown")] += 1
    dist = "  "
    for etype, cnt in sorted(type_counts.items()):
        emoji = ENTITY_EMOJI.get(etype, "⚪")
        dist += f"{emoji}{etype}:{cnt}  "
    print(dist)
    print()

# ─────────────────────────────── Main demo loop ───────────────────────────────
def load_model(ckpt_path: Path, label2id: dict):
    """Load tokenizer + model from checkpoint."""
    id2label = {v: k for k, v in label2id.items()}

    print(_c(f"\n  Loading model from:\n  {ckpt_path}", Fore.YELLOW))
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    model     = AutoModelForTokenClassification.from_pretrained(str(ckpt_path))

    # Device selection: CUDA > MPS > CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model.to(device)
    model.eval()
    print(_c(f"  ✅ Model loaded  |  device={device}  |  labels={len(id2label)}", Fore.GREEN))
    return tokenizer, model, id2label, device


def run_demo(tokenizer, model, id2label, model_name: str):
    last_fig  = None
    last_text = ""
    DEMO_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(_c(BANNER, Fore.CYAN))
    print(_c(f"  Loaded: {model_name}", Fore.GREEN))
    print(_c('  Type "help" for commands or paste a sentence to begin.\n', Fore.WHITE))

    while True:
        try:
            raw = input(_c(">>> ", Fore.GREEN)).strip()
        except (KeyboardInterrupt, EOFError):
            print(_c("\n\n  Bye! 👋\n", Fore.CYAN))
            break

        if not raw:
            continue

        cmd = raw.lower()

        # ── Built-in commands ─────────────────────────────────────────────────
        if cmd in ("quit", "exit", "q"):
            print(_c("\n  Bye! 👋\n", Fore.CYAN))
            break

        if cmd == "help":
            print(_c(HELP_TEXT, Fore.WHITE))
            continue

        if cmd == "clear":
            clear_screen()
            print(_c(BANNER, Fore.CYAN))
            continue

        if cmd == "model":
            print(_c(f"\n  Model : {model_name}", Fore.CYAN))
            device = next(model.parameters()).device
            print(_c(f"  Device: {device}", Fore.CYAN))
            print(_c(f"  Labels: {len(id2label)}\n", Fore.CYAN))
            continue

        if cmd == "examples":
            print(_c("\n  Example sentences:\n", Fore.CYAN))
            for n, ex in enumerate(EXAMPLES, 1):
                print(_c(f"  [{n}] ", Fore.YELLOW) + ex)
            print()
            continue

        if cmd == "save":
            if last_fig is None:
                print(_c("  ⚠️  No graph to save yet. Run a sentence first.\n", Fore.YELLOW))
            else:
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe = re.sub(r"[^\w]", "_", last_text[:30])
                out  = DEMO_OUT_DIR / f"kg_{ts}_{safe}.png"
                last_fig.savefig(str(out), dpi=150, bbox_inches="tight",
                                 facecolor=last_fig.get_facecolor())
                print(_c(f"  ✅ Saved → {out}\n", Fore.GREEN))
            continue

        # ── NER + Graph ───────────────────────────────────────────────────────
        print()
        print(_c(f'  Input: "{raw}"', Fore.WHITE))
        print()

        words, labels, entities = predict_entities(raw, tokenizer, model, id2label)

        # Print entity table
        print_entities_table(entities)

        # Build & display graph
        if len(entities) >= 2:
            G = build_cooccurrence_graph(entities)
            print_graph_stats(G)

            title = textwrap.shorten(raw, width=70, placeholder="...")
            fig   = draw_graph(G, title)

            # Close previous window before opening a new one
            if last_fig is not None:
                plt.close(last_fig)

            plt.show(block=False)
            plt.pause(0.1)
            last_fig  = fig
            last_text = raw
            print(_c('  Graph shown in popup window. Type "save" to export as PNG.\n',
                      Fore.WHITE))
        elif len(entities) == 1:
            print(_c("  ⚠️  Only 1 entity found — need ≥ 2 to draw a graph.\n",
                      Fore.YELLOW))
        else:
            print(_c("  ⚠️  No entities detected. Try a more scientific sentence.\n",
                      Fore.YELLOW))

# ──────────────────────────────── Entry point ─────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="SciERC NER Interactive Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model", default="scibert",
        help='Model to load: "scibert" (default), "bert", or an explicit checkpoint path.',
    )
    parser.add_argument(
        "--outputs", default=None,
        help="Path to the pipeline outputs/ directory (auto-detected if omitted).",
    )
    args = parser.parse_args()

    # ── Lazy heavy imports ────────────────────────────────────────────────────
    _lazy_imports()

    # ── Resolve base directory ────────────────────────────────────────────────
    script_dir = Path(__file__).parent
    base       = Path(args.outputs) if args.outputs else script_dir

    # ── Find label2id ─────────────────────────────────────────────────────────
    label2id_path = find_label2id(base)
    if label2id_path is None:
        print(_c("  ❌ Cannot find label2id.json. "
                 "Run the training pipeline first, or pass --outputs <dir>.", Fore.RED))
        sys.exit(1)
    with open(label2id_path) as f:
        label2id = json.load(f)

    # ── Find checkpoint ───────────────────────────────────────────────────────
    model_arg = args.model.lower()
    if os.path.isdir(args.model):
        ckpt_path  = Path(args.model)
        model_name = ckpt_path.name
    elif model_arg in ("bert", "bert-base"):
        ckpt_path  = find_checkpoint(base, "BERT")
        model_name = "BERT (bert-base-uncased)"
    else:  # default: scibert
        ckpt_path  = find_checkpoint(base, "SciBERT")
        model_name = "SciBERT (allenai/scibert_scivocab_uncased)"

    if ckpt_path is None or not ckpt_path.exists():
        print(_c(f"\n  ❌ Model checkpoint not found for '{args.model}'.", Fore.RED))
        print(_c(  "     The trained model needs to be available locally.", Fore.RED))
        print(_c(  "\n  How to fix:", Fore.YELLOW))
        print(_c(  "  1. Re-run FINAL_scierc_ner_EN.ipynb in Colab (models now save to Drive)", Fore.YELLOW))
        print(_c(  "  2. Download the checkpoint folder from Drive to this machine", Fore.YELLOW))
        print(_c(  "  3. Then run:  python FINAL_demo_ner.py --model <path/to/checkpoint>", Fore.YELLOW))
        print(_c(  "\n  Expected checkpoint location after Colab run:", Fore.WHITE))
        print(_c(  "  Google Drive → My Drive/scierc_outputs/models/SciBERT_ckpt/checkpoint-XXX/", Fore.WHITE))
        sys.exit(1)

    # ── Load & run ────────────────────────────────────────────────────────────
    tokenizer, model, id2label, _ = load_model(ckpt_path, label2id)
    run_demo(tokenizer, model, id2label, model_name)


if __name__ == "__main__":
    main()
