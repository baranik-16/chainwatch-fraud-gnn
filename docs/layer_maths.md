# From-Scratch GNN Layer Mathematics (`src/chainwatch/models/gnn_scratch.py`)

All three message-passing layers in ChainWatch are implemented directly in pure PyTorch without importing PyTorch Geometric inside the model code, and numerically verified against PyG reference layers (`atol=1e-5`) and `float64` finite-difference `gradcheck` in [`tests/test_gnn_parity.py`](../tests/test_gnn_parity.py).

Let $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ be a graph with $N = |\mathcal{V}|$ nodes, input features $X \in \mathbb{R}^{N \times F_{\text{in}}}$, and directed edge list $\mathcal{E} \subseteq \mathcal{V} \times \mathcal{V}$ where edge $(i \to j)$ passes a message from source node $i$ to destination node $j$.

---

## 1. Graph Convolutional Network (`GCNLayer`)

Following Kipf & Welling (2017), we first add remaining self-loops $(j, j)$ for every node $j$ that does not already carry one, forming $\tilde{\mathcal{E}}$ (with adjacency $\tilde{A} = A + I$). Let the destination-side degree be:

$$\tilde{d}_j = \sum_{(i \to j) \in \tilde{\mathcal{E}}} 1, \qquad c_{ij} = \tilde{d}_i^{-1/2}\,\tilde{d}_j^{-1/2}$$

with the convention $0^{-1/2} \mapsto 0$ for any isolated node when `add_self_loops=False`. After projecting features via $H = X W$ ($W \in \mathbb{R}^{F_{\text{in}} \times F_{\text{out}}}$), each destination node aggregates symmetrically normalized incoming messages:

$$h_j' = b + \sum_{(i \to j) \in \tilde{\mathcal{E}}} c_{ij}\, h_i$$

In PyTorch this runs in $O(|\tilde{\mathcal{E}}| F_{\text{out}})$ via `out.index_add_(0, dst, h[src] * norm.unsqueeze(-1))`, avoiding dense $N \times N$ matrices (critical for Elliptic's 203,769 nodes).

---

## 2. Multi-Head Graph Attention (`GATLayer`)

Following Veličković et al. (2018), when `add_self_loops=True` existing self-loops are stripped and replaced with one clean self-loop per node. For $K$ attention heads with per-head width $F_{\text{out}}$, each node is projected to $Z = X W \in \mathbb{R}^{N \times K \times F_{\text{out}}}$.

Rather than materializing concatenated pairs $[z_i \| z_j] \in \mathbb{R}^{|\mathcal{E}| \times 2 F_{\text{out}}}$, we decompose the attention vector $\mathbf{a}^{(k)} = [\mathbf{a}_{\text{src}}^{(k)} \| \mathbf{a}_{\text{dst}}^{(k)}]$ at node level:

$$s_{\text{src}, i}^{(k)} = \langle \mathbf{a}_{\text{src}}^{(k)}, z_i^{(k)} \rangle, \qquad s_{\text{dst}, j}^{(k)} = \langle \mathbf{a}_{\text{dst}}^{(k)}, z_j^{(k)} \rangle$$

$$e_{ij}^{(k)} = \text{LeakyReLU}_{\gamma}\!\left(s_{\text{src}, i}^{(k)} + s_{\text{dst}, j}^{(k)}\right), \quad \gamma = 0.2$$

### Numerically Stable Edge-Wise Softmax

To prevent `exp` overflow on high-magnitude logits, we compute the maximum logit per destination node $j$ and head $k$ via native `scatter_reduce_(reduce="amax")`:

$$m_j^{(k)} = \max_{(i \to j) \in \tilde{\mathcal{E}}} e_{ij}^{(k)}, \qquad \alpha_{ij}^{(k)} = \frac{\exp\!\left(e_{ij}^{(k)} - m_j^{(k)}\right)}{\sum_{(u \to j) \in \tilde{\mathcal{E}}} \exp\!\left(e_{uj}^{(k)} - m_j^{(k)}\right) + \varepsilon}$$

During training, attention dropout is applied directly to $\alpha_{ij}^{(k)}$ before aggregating:

$$h_j^{(k)} = \sum_{(i \to j) \in \tilde{\mathcal{E}}} \alpha_{ij}^{(k)}\, z_i^{(k)}$$

Heads are either concatenated ($h_j' = \|_{k=1}^K h_j^{(k)} + b$) or averaged ($h_j' = \frac{1}{K}\sum_{k=1}^K h_j^{(k)} + b$).

---

## 3. GraphSAGE Mean Aggregator (`SAGELayer`)

Following Hamilton et al. (2017), incoming neighbours are averaged without adding self-loops to the neighbour pool, keeping the root node transform strictly separate:

$$\bar{x}_{\mathcal{N}(j)} = \frac{1}{\max(1, |\mathcal{N}_{\text{in}}(j)|)} \sum_{(i \to j) \in \mathcal{E}} x_i$$

$$h_j' = W_{\text{neigh}}\, \bar{x}_{\mathcal{N}(j)} + W_{\text{root}}\, x_j + b$$

Clamping the denominator at `1.0` ensures isolated nodes ($|\mathcal{N}_{\text{in}}(j)| = 0$) receive a zero neighbour vector without `0/0` NaNs. Optionally, L2 row normalization $h_j' \leftarrow h_j' / \|h_j'\|_2$ is applied when `normalize=True`.

---

## 4. Multi-Layer Architecture, Residual & Raw-Feature Skip

Each full model (`ScratchGCN`, `ScratchGAT`, `ScratchGraphSAGE`) stacks $L \in \{1, 2, 3\}$ layers with normalization (`LayerNorm` or `BatchNorm1d`), optional residual projection $h^{(\ell)} \leftarrow \text{Norm}(\text{Conv}(h^{(\ell-1)})) + P_\ell(h^{(\ell-1)})$, ReLU, and dropout. When `raw_skip=True`, the final node embedding $h^{(L)} \in \mathbb{R}^{N \times d}$ is concatenated with the original input features $x \in \mathbb{R}^{N \times F_{\text{in}}}$ before the linear classifier head:

$$\hat{y}_j = \sigma\!\left(w^\top \left[h_j^{(L)} \,\|\, x_j\right] + b_{\text{head}}\right)$$

On heterophilous or feature-rich graphs like Elliptic, `raw_skip=True` mitigates over-smoothing by letting the classifier retain sharp local transaction signals alongside smoothed neighbourhood representations.
