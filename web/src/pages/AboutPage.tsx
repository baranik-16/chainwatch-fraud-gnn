import { AlertTriangle, Cpu, GitBranch, Layers, ShieldAlert } from 'lucide-react';
import { Card, DecodeText, Icon, MaskReveal } from '../components/ui';

export function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <MaskReveal>
        <div className="space-y-2">
          <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
            <DecodeText text="Methodology &" />{' '}
            <span className="font-serif-italic text-4xl font-normal text-[var(--heat-hot)] sm:text-5xl">
              honest
            </span>{' '}
            <DecodeText text="limitations" />
          </h1>
          <p className="text-sm text-[var(--ink-secondary)]">
            Every metric in ChainWatch is computed directly from saved experiments on the real
            Elliptic Bitcoin dataset — with strict causal splits and zero hard-coded numbers.
          </p>
        </div>
      </MaskReveal>

      {/* Honest Ethical & Research Caveat Banner */}
      <Card elevated className="border-[var(--border-accent)] bg-[var(--heat-hot-bg)]/50 p-5">
        <div className="flex items-start gap-3">
          <Icon icon={AlertTriangle} size={24} className="mt-0.5 text-[var(--heat-hot)]" />
          <div className="space-y-1.5 text-sm">
            <h2 className="font-semibold text-[var(--ink-primary)]">
              Research Prototype — Not a Compliance or Enforcement Tool
            </h2>
            <p className="leading-relaxed text-[var(--ink-secondary)]">
              ChainWatch is an academic ML/Graph-ML research portfolio prototype trained on
              anonymised Bitcoin graph features released by Elliptic &amp; MIT-IBM Watson AI Lab.
              Predicted risk scores are probabilistic research signals — never legal proof of
              illicit activity. False positives risk unfairly flagging benign counterparties, and
              post-shutdown recall collapse shows why automated AML scoring without human oversight
              and continuous retraining is unsafe in production.
            </p>
          </div>
        </div>
      </Card>

      <div className="grid gap-5 md:grid-cols-2">
        <Card className="space-y-3 p-5">
          <div className="flex items-center gap-2 font-semibold">
            <Icon icon={Layers} size={20} className="text-[var(--heat-cool)]" />
            Dataset &amp; Zero-Leakage Temporal Splits
          </div>
          <ul className="space-y-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
            <li>
              • <strong>203,769 nodes</strong>, <strong>234,355 directed edges</strong> across{' '}
              <strong>49 disjoint snapshots</strong> (`0` cross-timestep edges verified by unit
              tests).
            </li>
            <li>
              • <strong>Classes:</strong> 4,545 illicit (2.23%), 42,019 licit (20.62%), 157,205
              unknown (77.15% retained in message-passing graphs).
            </li>
            <li>
              • <strong>Causal splits:</strong> Optuna tuning strictly on <code>1–29 → 30–34</code>;
              final 5-seed retraining on <code>1–34</code> evaluated once on held-out{' '}
              <code>35–49</code>. Scalers fit strictly on training nodes; <code>time_step</code>{' '}
              excluded from features.
            </li>
          </ul>
        </Card>

        <Card className="space-y-3 p-5">
          <div className="flex items-center gap-2 font-semibold">
            <Icon icon={Cpu} size={20} className="text-[var(--heat-warm)]" />
            From-Scratch PyTorch GNNs &amp; Parity
          </div>
          <ul className="space-y-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
            <li>
              • <strong>GCNLayer, GATLayer, SAGELayer</strong> implemented purely in PyTorch via{' '}
              <code>index_add_</code> and numerically stable scatter-max edge softmax — zero PyG
              imports inside model code.
            </li>
            <li>
              • Numerically validated against PyG reference layers to <code>atol=1e-5</code> on
              random graphs, real Elliptic step-1 subgraphs, isolated nodes, self-loops, and
              duplicate edges, plus <code>float64</code> finite-difference <code>gradcheck</code>.
            </li>
            <li>
              • Includes a <strong>Hybrid ScratchSAGE + XGBoost</strong> model and a strictly causal
              temporal <strong>EvolveGCN-GRU</strong> snapshot sequence model.
            </li>
          </ul>
        </Card>

        <Card className="space-y-3 p-5">
          <div className="flex items-center gap-2 font-semibold">
            <Icon icon={ShieldAlert} size={20} className="text-[var(--heat-hot)]" />
            Why GBDTs Beat Pure GNNs Here
          </div>
          <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
            On <code>local</code>-only features (93 cols), from-scratch GNNs beat tabular MLPs by
            +9.3 PR-AUC points, proving message passing learns genuine graph context. On the full
            165 features (which already include 72 1-hop aggregated neighbour features),{' '}
            <strong>CatBoost</strong> (0.8161 PR-AUC, 0.8229 F1) outperforms pure{' '}
            <strong>ScratchGCN</strong> (0.7240) because tree splits on local features resist the
            10× covariate shift in aggregated neighbour statistics after step 43.
          </p>
        </Card>

        <Card className="space-y-3 p-5">
          <div className="flex items-center gap-2 font-semibold">
            <Icon icon={GitBranch} size={20} className="text-[var(--heat-mild)]" />
            Demo Pack &amp; Reproducibility
          </div>
          <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
            This web app runs directly against the committed <strong>3.80 MB</strong> precomputed
            demo pack in <code>artifacts/</code> (100% of all 67,504 test transactions and 77,512
            directed test edges, plus 18,170 exact TreeSHAP profiles), and automatically enables
            live CatBoost scoring when local checkpoints and <code>data/processed/</code> are
            present.
          </p>
        </Card>
      </div>
    </div>
  );
}
