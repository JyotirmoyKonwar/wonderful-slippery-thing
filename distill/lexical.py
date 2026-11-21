"""Lexical features and the wide linear model (moved here from cheap/common.py; used by kd2, kd4, kd_bench_t4).

Everything here works on the `Function` text only (competition rule 1). Projectname is
used for error analysis and is never a model input.

Contents
  data      load_data(): official train/test plus the same 10% stratified dev split as
            the transformer notebooks (random_state=0, stratified on the joint label).
  text      comments(), strip_comments(), mat_tag(): the MAT tag rule as a feature.
  features  hand_features(): ~150 CWE-inspired counts (dangerous calls, sizeof
            patterns, unchecked allocations, switch/case structure, ...).
            LexicalFeaturizer: TF-IDF over code tokens, comment words, optional char
            n-grams, plus standardised dense features, in one sparse matrix.
  model     WideLinear: one sparse linear layer with 2 outputs (one model, both tasks).
  metrics   best_thresholds(), scores(), by_group(), composite score.
  timing    timed_predict(): mirrors the official loop (profiler + 10 reps per batch,
            inside the timed region).
"""

import math
import re
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

TASKS = ["Vulnerability", "MAT"]
DATASET = "NLBSE/nlbse27-code-comment-classification"
MAX_RUNTIME, MAX_GFLOPS = 1000, 3_000_000

# MADE-WIC sources. OSPR rows get only the rule-based W weakness label; Big-Vul and Devign
# rows get W OR the original commit-based label.
PROJECT_GROUP = {
    "Linux Kernel": "OSPR (W only)", "Chromium": "OSPR (W only)", "Mozilla Firefox": "OSPR (W only)",
    "qemu": "Devign", "FFmpeg": "Devign",
}


def project_group(name):
    return PROJECT_GROUP.get(name, "Big-Vul")


# ----------------------------------------------------------------------------- data
def load_data(sample=0, dev_frac=0.1, seed=0):
    """Returns dict with Xtr/Ytr/Gtr (train minus dev), Xdev/..., Xte/... ; G = project group."""
    from datasets import load_dataset
    ds = load_dataset(DATASET)
    X = list(ds["train"]["Function"]); Y = np.array(ds["train"]["Label"], dtype=np.int64)
    P = list(ds["train"]["Projectname"])
    Xte = list(ds["test"]["Function"]); Yte = np.array(ds["test"]["Label"], dtype=np.int64)
    Pte = list(ds["test"]["Projectname"])
    if sample:
        keep = np.random.default_rng(seed).choice(len(X), sample, replace=False)
        X = [X[i] for i in keep]; Y = Y[keep]; P = [P[i] for i in keep]
        keep = np.random.default_rng(seed + 1).choice(len(Xte), max(sample // 7, 2000), replace=False)
        Xte = [Xte[i] for i in keep]; Yte = Yte[keep]; Pte = [Pte[i] for i in keep]
    i_tr, i_dev = train_test_split(np.arange(len(X)), test_size=dev_frac,
                                   stratify=[f"{a}{b}" for a, b in Y], random_state=seed)
    d = dict(
        Xall=X, Yall=Y, Pall=P,
        Xtr=[X[i] for i in i_tr], Ytr=Y[i_tr], Ptr=[P[i] for i in i_tr],
        Xdev=[X[i] for i in i_dev], Ydev=Y[i_dev], Pdev=[P[i] for i in i_dev],
        Xte=Xte, Yte=Yte, Pte=Pte, i_tr=i_tr, i_dev=i_dev,
    )
    for k in ["all", "tr", "dev", "te"]:
        d["G" + k] = np.array([project_group(p) for p in d["P" + k]])
    print(f"train={len(d['Xtr'])} dev={len(d['Xdev'])} test={len(d['Xte'])} "
          f"| positive rate train {d['Ytr'].mean(0).round(4)}")
    return d


# ----------------------------------------------------------------------------- text
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
STRING_RE = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')
MAT_TAG_RE = re.compile(r"\b(todo|fixme|xxx|hack)\b", re.I)
CODE_TOKEN_RE = r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|&&|\|\||<<|>>|\+\+|--|[^\sA-Za-z0-9_]"


def comments(code):
    return " ".join(COMMENT_RE.findall(code))


def strip_comments(code):
    return COMMENT_RE.sub(" ", code)


def mat_tag(code):
    """The MAT labelling rule (TODO/FIXME/XXX/HACK in a comment), used as an input feature."""
    return int(bool(MAT_TAG_RE.search(comments(code))))


# ----------------------------------------------------------------------------- hand features
CALLS = """memcpy memmove memset memcmp bcopy strcpy strncpy strlcpy strscpy strcat strncat strlcat
sprintf vsprintf snprintf vsnprintf scnprintf vscnprintf gets fgets scanf sscanf fscanf strlen strnlen
strcmp strncmp strcasecmp strchr strrchr strstr strtok strdup kstrdup atoi atol strtol strtoul
simple_strtoul kstrtoul kstrtoint malloc calloc realloc alloca free kmalloc kzalloc kcalloc krealloc
kmemdup kfree kvfree kvmalloc kvzalloc vmalloc vzalloc vfree devm_kzalloc devm_kmalloc devm_kcalloc
kmalloc_array kmem_cache_alloc kmem_cache_free g_malloc g_malloc0 g_new g_new0 g_free g_strdup
av_malloc av_mallocz av_realloc av_free av_freep av_log copy_from_user copy_to_user get_user
put_user access_ok read write fread fwrite fopen fclose open close system popen exec execl rand srand
printf fprintf printk pr_err pr_info pr_debug dev_err dev_warn dev_info dev_dbg BUG_ON WARN_ON
assert spin_lock spin_unlock spin_lock_irqsave spin_unlock_irqrestore mutex_lock mutex_unlock
rcu_read_lock rcu_read_unlock skb_put skb_pull skb_push ntohs ntohl htons htonl le16_to_cpu
le32_to_cpu cpu_to_le16 cpu_to_le32 min max min_t max_t ARRAY_SIZE IS_ERR PTR_ERR ERR_PTR
unlikely likely list_add list_del container_of dma_alloc_coherent dma_free_coherent ioremap
iounmap readl writel request_irq free_irq platform_get_resource memdup_user
""".split()
CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
ALLOC = r"(?:malloc|calloc|realloc|kmalloc|kzalloc|kcalloc|krealloc|kmemdup|vmalloc|vzalloc|kvmalloc|kvzalloc|devm_kzalloc|devm_kmalloc|devm_kcalloc|kmalloc_array|kmem_cache_alloc|g_malloc|g_malloc0|g_new|g_new0|av_malloc|av_mallocz|av_realloc|memdup_user|strdup|kstrdup)"
ALLOC_ASSIGN_RE = re.compile(r"([A-Za-z_][\w\.\->\[\]]*)\s*=\s*(?:\([^()]*\)\s*)?" + ALLOC + r"\s*\(")
ALLOC_MUL_RE = re.compile(r"\b" + ALLOC + r"\s*\([^;]*?\*")
FREE_RE = re.compile(r"\b(?:free|kfree|kvfree|vfree|g_free|av_free|av_freep)\s*\(\s*&?\s*([\w\.\->]+)")
PTR_DECL_RE = re.compile(r"\b[A-Za-z_]\w*\s*\*+\s*([A-Za-z_]\w*)\s*(?:[;=,)\[])")
SIZEOF_RE = re.compile(r"\bsizeof\s*\(?\s*([*&]?)\s*([A-Za-z_]\w*)")
ARR_DECL_RE = re.compile(r"\b(?:unsigned\s+|signed\s+|const\s+|static\s+)*[A-Za-z_]\w*\s+[A-Za-z_]\w*\s*\[\s*([^\]]*)\]\s*[;=]")
CHAR_ARR_RE = re.compile(r"\b(?:unsigned\s+)?(?:char|u8|uint8_t|__u8|gchar|wchar_t)\s+[A-Za-z_]\w*\s*\[")
IDX_ARITH_RE = re.compile(r"\[[^\]\[]*[+\-*/][^\]\[]*\]")
ASSIGN_IN_IF_RE = re.compile(r"\b(?:if|while)\s*\(\s*\(?[^;{}]*?[^=!<>+\-*/%&|^]=[^=][^;{}]*?\)")
FOR_LE_RE = re.compile(r"\bfor\s*\([^;]*;[^;]*<=")
CAST_RE = re.compile(r"\(\s*(?:const\s+)?(?:unsigned\s+|signed\s+)?(?:char|short|int|long|u8|u16|u32|u64|s8|s16|s32|s64|size_t|ssize_t|uint\d+_t|int\d+_t|void)\s*\**\s*\)")
NULL_CHECK_TMPL = r"(?:!\s*{v}\b|\b{v}\s*[!=]=\s*NULL|NULL\s*[!=]=\s*{v}\b|IS_ERR(?:_OR_NULL)?\s*\(\s*{v}\b|\bif\s*\(\s*{v}\s*\))"
KEYWORDS = ["if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue",
            "goto", "return", "sizeof", "unsigned", "signed", "int", "char", "long", "short", "void",
            "struct", "union", "enum", "const", "static", "inline", "volatile", "size_t", "NULL",
            "u8", "u16", "u32", "u64", "s32", "uint8_t", "uint32_t", "int32_t", "bool", "true", "false"]
KEYWORD_RE = re.compile(r"\b(" + "|".join(KEYWORDS) + r")\b")
OPS = {"arrow": "->", "deref_amp": "&", "star": "*", "plus": "+", "minus": "-", "lshift": "<<",
       "rshift": ">>", "lbracket": "[", "semicolon": ";", "comma": ",", "question": "?",
       "incr": "++", "decr": "--", "le": "<=", "ge": ">=", "neq": "!="}
SATD_WORDS = ["workaround", "temporary", "kludge", "ugly", "broken", "hardcoded", "fix this",
              "not supported", "not implemented", "should", "may be", "unsafe", "bug"]


def hand_features(code):
    """CWE-inspired counts computed from one function. Returns a list of floats (see FEATURE_NAMES)."""
    cm = comments(code)
    src = STRING_RE.sub('""', strip_comments(code))
    f = []
    calls = Counter(CALL_RE.findall(src))
    f += [calls.get(c, 0) for c in CALLS]
    f += [sum(calls.values()), len(calls)]
    kw = Counter(KEYWORD_RE.findall(src))
    f += [kw.get(k, 0) for k in KEYWORDS]
    f += [src.count(o) for o in OPS.values()]
    # sizeof patterns
    ptrs = set(PTR_DECL_RE.findall(src))
    sz = SIZEOF_RE.findall(src)
    f += [sum(1 for a, _ in sz if a == "*"), sum(1 for a, v in sz if a == "" and v in ptrs),
          len(ptrs)]
    # allocations: unchecked, size arithmetic, frees, double frees
    allocs = ALLOC_ASSIGN_RE.findall(src)
    unchecked = 0
    for v in allocs:
        base = re.escape(v.strip())
        if not re.search(NULL_CHECK_TMPL.format(v=base), src):
            unchecked += 1
    frees = Counter(FREE_RE.findall(src))
    f += [len(allocs), unchecked, len(ALLOC_MUL_RE.findall(src)), sum(frees.values()),
          sum(1 for c in frees.values() if c > 1)]
    # arrays and indexing
    arr = ARR_DECL_RE.findall(src)
    f += [len(arr), sum(1 for a in arr if a.strip().isdigit()), sum(1 for a in arr if a.strip() == ""),
          len(CHAR_ARR_RE.findall(src)), len(IDX_ARITH_RE.findall(src))]
    # control flow smells
    sw, df, case, brk = kw.get("switch", 0), kw.get("default", 0), kw.get("case", 0), kw.get("break", 0)
    f += [max(sw - df, 0), max(case - brk, 0), len(ASSIGN_IN_IF_RE.findall(src)),
          len(FOR_LE_RE.findall(src)), len(CAST_RE.findall(src))]
    # locking balance
    f += [abs(calls.get("spin_lock", 0) + calls.get("spin_lock_irqsave", 0) - calls.get("spin_unlock", 0)
              - calls.get("spin_unlock_irqrestore", 0)),
          abs(calls.get("mutex_lock", 0) - calls.get("mutex_unlock", 0))]
    # literals and format strings
    strings = STRING_RE.findall(strip_comments(code))
    f += [len(strings), sum(s.count("%s") for s in strings), sum(s.count("%n") for s in strings),
          len(re.findall(r"\b0x[0-9A-Fa-f]+", src)), len(re.findall(r"\b\d+\b", src)),
          len(re.findall(r"-E[A-Z]{2,}\b", src))]
    # size and shape
    lines = code.count("\n") + 1
    depth = maxd = 0
    for ch in src:
        if ch == "{":
            depth += 1; maxd = max(maxd, depth)
        elif ch == "}":
            depth -= 1
    head = src.split("{", 1)[0]
    f += [len(code), lines, len(src.split()), maxd, head.count(",") + (0 if "()" in head.replace(" ", "") else 1),
          int(head.lstrip().startswith("static")), int(bool(re.match(r"\s*(?:static\s+)?(?:inline\s+)?void\b", head)))]
    # comments (MAT signal)
    low = cm.lower()
    tags = Counter(m.lower() for m in MAT_TAG_RE.findall(cm))
    f += [int(bool(tags)), sum(tags.values())] + [tags.get(t, 0) for t in ["todo", "fixme", "xxx", "hack"]]
    f += [len(COMMENT_RE.findall(code)), len(cm), int(bool(cm))] + [low.count(w) for w in SATD_WORDS]
    return f


FEATURE_NAMES = (
    [f"call_{c}" for c in CALLS] + ["n_calls", "n_distinct_calls"]
    + [f"kw_{k}" for k in KEYWORDS] + [f"op_{o}" for o in OPS]
    + ["sizeof_deref", "sizeof_pointer_var", "n_pointer_decls"]
    + ["alloc_assign", "alloc_unchecked", "alloc_size_mul", "n_free", "double_free_var"]
    + ["arr_decl", "arr_decl_const", "arr_decl_empty", "char_arr_decl", "index_arith"]
    + ["switch_no_default", "case_minus_break", "assign_in_cond", "for_le", "n_casts"]
    + ["spinlock_imbalance", "mutex_imbalance"]
    + ["n_strings", "fmt_s", "fmt_n", "n_hex", "n_numbers", "n_errcodes"]
    + ["n_chars", "n_lines", "n_ws_tokens", "max_depth", "n_params", "is_static", "returns_void"]
    + ["mat_tag", "mat_tag_count", "tag_todo", "tag_fixme", "tag_xxx", "tag_hack"]
    + ["n_comments", "comment_chars", "has_comment"] + [f"satd_{w.replace(' ', '_')}" for w in SATD_WORDS]
)


def hand_feature_matrix(texts, n_jobs=-1, chunksize=500):
    """Hand features for many functions, in parallel. Returns float32 array [n, len(FEATURE_NAMES)]."""
    import multiprocessing as mp
    n_jobs = mp.cpu_count() if n_jobs == -1 else n_jobs
    if n_jobs > 1 and len(texts) > 5000:
        with mp.Pool(n_jobs) as pool:
            rows = pool.map(hand_features, texts, chunksize=chunksize)
    else:
        rows = [hand_features(t) for t in texts]
    M = np.asarray(rows, dtype=np.float32)
    assert M.shape[1] == len(FEATURE_NAMES), (M.shape, len(FEATURE_NAMES))
    return M


# ----------------------------------------------------------------------------- lexical
class LexicalFeaturizer:
    """TF-IDF over code tokens (1-2 grams), comment words (1-2 grams), optional char n-grams,
    plus dense features (log1p + standardised), stacked into one CSR matrix."""

    def __init__(self, code_max=400_000, comment_max=100_000, char_max=0, min_df=3):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.code = TfidfVectorizer(token_pattern=CODE_TOKEN_RE, lowercase=False, ngram_range=(1, 2),
                                    min_df=min_df, max_features=code_max, sublinear_tf=True, dtype=np.float32)
        self.cmt = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                   max_features=comment_max, sublinear_tf=True, dtype=np.float32)
        self.char = (TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=char_max,
                                     sublinear_tf=True, dtype=np.float32) if char_max else None)
        self.mu = self.sd = None

    def _dense(self, D, fit):
        D = np.log1p(np.maximum(D, 0)).astype(np.float32)
        if fit:
            self.mu, self.sd = D.mean(0), D.std(0) + 1e-6
        return np.clip((D - self.mu) / self.sd, -5, 5)

    def fit_transform(self, texts, dense=None):
        return self._run(texts, dense, fit=True)

    def transform(self, texts, dense=None):
        return self._run(texts, dense, fit=False)

    def _run(self, texts, dense, fit):
        f = (lambda v, d: v.fit_transform(d)) if fit else (lambda v, d: v.transform(d))
        parts = [f(self.code, [strip_comments(t) for t in texts]), f(self.cmt, [comments(t) for t in texts])]
        if self.char is not None:
            parts.append(f(self.char, texts))
        if dense is not None:
            parts.append(sp.csr_matrix(self._dense(dense, fit)))
        return sp.hstack(parts, format="csr", dtype=np.float32)


# ----------------------------------------------------------------------------- model
def _torch():
    import torch
    return torch


def csr_to_torch(X):
    torch = _torch()
    X = X.tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(X.indptr.astype(np.int64)),
                                   torch.from_numpy(X.indices.astype(np.int64)),
                                   torch.from_numpy(X.data.astype(np.float32)), size=X.shape)


def make_wide_linear(n_features, prior):
    """One sparse linear layer, 2 logits [vuln, MAT]: a single multitask model."""
    torch = _torch()

    class WideLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.W = torch.nn.Parameter(torch.zeros(n_features, 2))
            p = np.clip(np.asarray(prior, dtype=np.float64), 1e-4, 1 - 1e-4)
            self.b = torch.nn.Parameter(torch.tensor(np.log(p / (1 - p)), dtype=torch.float32))

        def forward(self, X):
            return X @ self.W + self.b

    return WideLinear()


def train_wide_linear(Xtr, Ytr, Xdev, Ydev, epochs=10, bs=512, lr=3e-2, l2=1e-7, pos_weight=(1.0, 1.0),
                      seed=0, verbose=True):
    """Adam on BCE; picks the epoch with the best dev mean F1 (dev-tuned thresholds)."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_wide_linear(Xtr.shape[1], Ytr.mean(0))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pw = torch.tensor(pos_weight, dtype=torch.float32)
    Yt = torch.from_numpy(Ytr.astype(np.float32))
    Xdev_t = csr_to_torch(Xdev)
    best, best_state, log = -1, None, []
    for ep in range(epochs):
        t0 = time.time(); model.train(); tot = 0.0
        order = rng.permutation(Xtr.shape[0])
        for s in range(0, len(order), bs):
            idx = np.sort(order[s:s + bs])
            logits = model(csr_to_torch(Xtr[idx]))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, Yt[idx], pos_weight=pw)
            if l2:
                loss = loss + l2 * (model.W ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            Pdev = torch.sigmoid(model(Xdev_t)).numpy()
        thr = best_thresholds(Ydev, Pdev); r = scores(Ydev, Pdev, thr)
        log.append(dict(epoch=ep + 1, loss=tot / Xtr.shape[0], dev=r, thr=thr))
        if verbose:
            print(f"epoch {ep + 1}: loss {tot / Xtr.shape[0]:.4f} | dev vuln {r['Vulnerability']['f1']:.4f} "
                  f"MAT {r['MAT']['f1']:.4f} mean {r['Average']['f1']:.4f} thr {thr} ({time.time() - t0:.0f}s)",
                  flush=True)
        if r["Average"]["f1"] > best:
            best = r["Average"]["f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    return model, log


def predict_wide_linear(model, X, bs=8192):
    torch = _torch()
    out = []
    with torch.no_grad():
        for s in range(0, X.shape[0], bs):
            out.append(torch.sigmoid(model(csr_to_torch(X[s:s + bs]))).numpy())
    return np.vstack(out)


# ----------------------------------------------------------------------------- metrics
def best_thresholds(Y, P, grid=None):
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2) if grid is None else grid
    return [float(grid[int(np.argmax([f1_score(Y[:, j], P[:, j] >= t, zero_division=0) for t in grid]))])
            for j in range(Y.shape[1])]


def scores(Y, P, thr):
    res = {}
    for j, t in enumerate(TASKS):
        p = P[:, j] >= thr[j]
        res[t] = dict(accuracy=accuracy_score(Y[:, j], p), precision=precision_score(Y[:, j], p, zero_division=0),
                      recall=recall_score(Y[:, j], p, zero_division=0), f1=f1_score(Y[:, j], p, zero_division=0))
    res["Average"] = {k: float(np.mean([res[t][k] for t in TASKS])) for k in res[TASKS[0]]}
    return res


def score_table(res):
    import pandas as pd
    return pd.DataFrame(res).T[["accuracy", "precision", "recall", "f1"]].round(4)


def by_group(Y, P, thr, groups):
    """Per project-group P/R/F1 for both tasks."""
    import pandas as pd
    rows = []
    for g in sorted(set(groups)) + ["ALL"]:
        m = np.ones(len(groups), bool) if g == "ALL" else (np.asarray(groups) == g)
        for j, t in enumerate(TASKS):
            y, p = Y[m, j], P[m, j] >= thr[j]
            rows.append(dict(group=g, task=t, n=int(m.sum()), positives=int(y.sum()),
                             precision=precision_score(y, p, zero_division=0),
                             recall=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0),
                             FN=int(((y == 1) & ~p).sum()), FP=int(((y == 0) & p).sum())))
    return pd.DataFrame(rows).round(4)


def composite(f1, runtime_s, gflops):
    return (0.6 * f1 + 0.2 * max((MAX_RUNTIME - runtime_s) / MAX_RUNTIME, 0)
            + 0.2 * max((MAX_GFLOPS - gflops) / MAX_GFLOPS, 0))


def score_report(f1, runtime_s, gflops_profiler, gflops_analytic, prep_s=0.0):
    """Prints and returns the composite score on the public test, plus a projection for the 2x
    larger hidden test (the official code sums runtime/FLOPs over the split)."""
    g = max(gflops_profiler, gflops_analytic)
    out = dict(mean_f1=f1, runtime_s=runtime_s, gflops_profiler=gflops_profiler,
               gflops_analytic=gflops_analytic, preprocessing_s=prep_s,
               score_public=composite(f1, runtime_s, g), score_hidden_2x=composite(f1, 2 * runtime_s, 2 * g),
               score_public_incl_prep=composite(f1, runtime_s + prep_s, g))
    print(f"mean F1 {f1:.4f} | runtime {runtime_s:.2f}s | GFLOPs profiler {gflops_profiler:,.1f} "
          f"analytic {gflops_analytic:,.1f} | preprocessing {prep_s:.1f}s")
    print(f"score public {out['score_public']:.4f} | hidden (2x cost) {out['score_hidden_2x']:.4f} | "
          f"public if preprocessing were timed {out['score_public_incl_prep']:.4f}")
    print("reference: CodeT5-small public 0.9248 / hidden 0.8920; CodeBERT baseline public 0.7299")
    return out


# ----------------------------------------------------------------------------- timing
def timed_predict(predict_batch, batches, reps=10):
    """Mirror of the official loop: for each batch, the profiler and `reps` forward passes sit
    inside the timed region; runtime and FLOPs are averaged over reps.
    predict_batch(batch) -> np.ndarray of probabilities for that batch."""
    torch = _torch()
    total_t, total_f, outs = 0.0, 0.0, []
    for b in batches:
        begin = time.time()
        with torch.no_grad():
            with torch.profiler.profile(with_flops=True) as p:
                for _ in range(reps):
                    out = predict_batch(b)
        total_t += time.time() - begin
        total_f += sum(k.flops for k in p.key_averages()) / 1e9
        outs.append(out)
    return np.vstack(outs), total_t / reps, total_f / reps


def output_dir(run_name):
    """Kaggle: /kaggle/working/runs; Colab: Drive if mountable, else /content/runs; local: runs/."""
    import os
    if os.path.isdir("/kaggle/working"):
        base = "/kaggle/working/runs"
    elif os.path.isdir("/content"):
        base = "/content/runs"
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            base = "/content/drive/MyDrive/nlbse27_runs"
        except Exception as e:  # noqa: BLE001
            print("Drive not mounted, saving locally:", e)
    else:
        base = "runs"
    out = os.path.join(base, run_name)
    os.makedirs(out, exist_ok=True)
    print("outputs ->", out)
    return out
